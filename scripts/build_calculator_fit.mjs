// The fit of the scenario the calculator opens with, so that the published page shows it without fitting.
//   node scripts/build_calculator_fit.mjs _site/starter-fit.mjs
// .github/workflows/pages.yml runs it over the placeholder site/starter-fit.mjs before it publishes the site.
import {writeFileSync} from 'node:fs';
import {configure, fitScenario} from '../site/engine.mjs';
import {applyPreset} from '../site/models.mjs';
import {STARTS} from '../site/starts.mjs';

const config = configure(applyPreset(STARTS[0].scenario, 'sonnet'));
writeFileSync(process.argv[2], `export default ${JSON.stringify(fitScenario(config))};\n`);
